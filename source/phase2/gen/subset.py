"""Audit selected saved or newly simulated jobs and match them to the published first episodes.

No CUDA or network is used. Never aggregate an incomplete grid as if it were the full study.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from design import ROOT
from collect import harvest,csv
from analyze_study import check_design,registry
from stats import IDS,summarize,contrast,get_xy

DEFAULT='s10131_mass150'
FIELDS=IDS+['job','arm','world','last_tick','end_frame','n_live','success','clip_completed',
        'time_out','pen_pos_limit','pen_tilt_limit','dropped','unstable','overflow','hold_failure']

def evaluate(data,out,names,expect_same=False,original=None):
    data,out=Path(data).resolve(),Path(out).resolve()
    for source in {ROOT,data}:
        if out==source or any(out.is_relative_to(source/k) for k in (
                'gen','abc','unitree','bank','meta','prior','tables','runs','logs','geometry','results')):
            raise ValueError('Use a separate audit output folder.')
    if not names or len(set(names))!=len(names):
        raise ValueError('Supply at least one job, without duplicates.')
    valid=registry()
    for k in names:
        if k not in valid:raise KeyError(k)
        if not (data/'runs'/k/'complete.json').is_file():raise FileNotFoundError(k)
        if k.startswith(('clock','turn','pace','bend')) and not (data/'runs/s10021_base/reference.npz').exists():
            raise FileNotFoundError('The time transformation audit also needs the s10021_base reference.')
    df=harvest(data,out,deep=True,only=set(names))
    check_design(data,df,out,strict=False)
    if original is None:original=ROOT/'tables/outcomes.csv'
    pieces=[v[v.job.isin(names)] for v in pd.read_csv(original,usecols=FIELDS,chunksize=50000)]
    old=pd.concat(pieces,ignore_index=True)
    key=['job','arm',*IDS]
    dup=df[FIELDS].set_index(key).sort_index()
    ref=old[FIELDS].set_index(key).sort_index()
    assert ref.index.is_unique and dup.index.is_unique and dup.index.equals(ref.index)
    if expect_same:
        pd.testing.assert_frame_equal(dup,ref,check_dtype=False,check_exact=True)
    assert np.array_equal(dup.world,ref.world)
    rates=[];effects=[];match=[]
    for name,g in df.groupby('job'):
        for arm,z in g.groupby('arm'):
            rates.append(dict(job=name,arm=arm,**summarize(z)))
            d=dup.loc[(name,arm)];b=ref.loc[(name,arm)]
            same=(d==b).all(axis=1)
            match.append(dict(job=name,arm=arm,identical_endpoints=int(same.sum()),
                      shifted_last_tick=int((d.last_tick!=b.last_tick).sum()),**contrast(d.success,b.success)))
        xy=get_xy(g)
        for a,b in [('B','A'),('C','B'),('C','A')]:
            if a in xy and b in xy:
                effects.append(dict(job=name,contrast=a+'-'+b,**contrast(xy[a],xy[b])))
    csv(out/'subset_rates.csv',rates)
    csv(out/'subset_differences.csv',pd.DataFrame(effects) if effects else pd.DataFrame(columns=['job','contrast','n','diff','lo','hi']))
    csv(out/'subset_repeat.csv',match)
    print(pd.DataFrame(rates)[['job','arm','success','n','rate','wilson_lo','wilson_hi']].to_string(index=False))
    if effects:
        print(pd.DataFrame(effects)[['job','contrast','n','diff','lo','hi','better','worse']].to_string(index=False))
    print('Compared',len(df),'episodes with the archived outcomes.',
          sum(v['identical_endpoints'] for v in match),'identical endpoints.',flush=True)
    return df

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'reanalysis/subset')
    p.add_argument('--jobs',nargs='+',default=[DEFAULT])
    p.add_argument('--expect-same',action='store_true',help='Require exact agreement with the archived episode flags and timing')
    a=p.parse_args()
    evaluate(a.data,a.out,a.jobs,a.expect_same or a.data.resolve()==ROOT)

