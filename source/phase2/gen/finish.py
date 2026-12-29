"""Finite supplementary study. Reuses all completed point directories."""
import argparse
from pathlib import Path
from matrix import plan,pipeline,ROOT

def batches():
    # The first four workers previously partitioned 'other', last two 'confirm'.
    # Fixed offsets approximate outstanding work at time of scheduling.
    loads=[2,2,2,0,5,5]
    slots=[[] for _ in loads]
    seen=set()
    for stages in [('mechanism','previous','load','inertia','retime','grip'),
                   ('reference','tapes','bg','isolate_length','bridge','refine'),
                   ('clearance','lift')]:
        group=[list(plan(stage)) for stage in stages]
        for level in range(max(map(len,group))):
            for stage,rows in zip(stages,group):
                if level>=len(rows): continue
                name,argv=rows[level]
                if name in {'clear10021_diameter24','clear10021_base','lift10021_base','lift10021_length410'}:
                    continue
                assert name not in seen
                seen.add(name)
                n=argv.index('--groups')+1
                arms=argv[n:]
                arms=arms[:next((i for i,v in enumerate(arms) if v.startswith('--')),len(arms))]
                lane=loads.index(min(loads))
                if stage=='reference' and any(k.startswith(('F','D')) for k,_ in slots[lane]):
                    lane=min((j for j in range(len(loads)) if j!=lane),key=loads.__getitem__)
                weight=.22+sum(1.12 if g[0] in 'CYXZFDT' else 1. for g in arms)
                if int(argv[argv.index('--per-clip')+1])>100: weight*=1.24
                loads[lane]+=weight
                slots[lane].append((name,argv))
    return slots,loads

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--lane',type=int,choices=list(range(6)))
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--root',type=Path,default=ROOT)
    a=parser.parse_args()
    lanes,times=batches()
    if a.show:
        for i,(l,w) in enumerate(zip(lanes,times)):
            print(i,round(w,1),len(l),*(k for k,_ in l))
    else:
        assert a.lane is not None
        pipeline(lanes[a.lane],a.root/'runs',a.root/'logs',a.root/'bank',a.root/'results/bank')

