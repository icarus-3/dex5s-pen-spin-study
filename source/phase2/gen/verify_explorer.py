"""Recount the figure's individual outcomes after serialization, without relying on the plotting code."""
import argparse,base64,json
from pathlib import Path
import pandas as pd
import numpy as np
from design import CLIPS,ROOT

def validate(folder,file):
    html=file.read_text(encoding='utf8')
    mark='<script type="application/json" id="data">'
    assert html.count(mark)==1
    doc=json.loads(html.split(mark,1)[1].split('</script>',1)[0])
    assert tuple(doc['order'])==CLIPS
    db=doc['worlds']
    flags=['success','pen_pos_limit','pen_tilt_limit','dropped','hold_failure','time_out','clip_completed','unstable']
    assert flags==db['names']
    raw=pd.read_csv(folder/'outcomes.csv',usecols=['job','arm','clip','row','world','seed','last_tick','end_frame',*flags])
    groups=raw.groupby(['job','arm'])
    represented={}
    total=0
    for job,span in db['records'].items():
        for arm,coded in span['values'].items():
            z=groups.get_group((job,arm)).sort_values('world')
            n=span['n']
            buf=np.frombuffer(base64.b64decode(coded,validate=True),dtype=[('t','<u2'),('b','u1')])
            assert len(z)==len(buf)==len(CLIPS)*n
            assert z.seed.eq(span['seed']).all() and np.array_equal(z.world,np.arange(len(buf)))
            assert np.array_equal(z['clip'],np.repeat(CLIPS,n)) and np.array_equal(z.row,np.tile(np.arange(n),len(CLIPS)))
            assert np.array_equal(buf['t'],z.last_tick)
            assert np.array_equal(buf['t'].astype(int)-49,z.end_frame)
            for i,key in enumerate(flags):assert np.array_equal((buf['b']>>i)&1,z[key])
            represented[job,arm]=buf['b'].reshape(len(CLIPS),n)
            total+=len(buf)
    used=set()
    cards=0
    def result(job,arm):
        used.add((job,arm))
        return represented[job,arm]
    expected_keys=set()
    for factor,batches in doc['metadata'].items():
        for study,points in batches['levels'].items():
            key=study+'_'+factor
            expected_keys.add(key)
            listing=db['lookup'][key]
            assert len(listing)==len(points)
            for point,entries in zip(points,listing,strict=True):
                assert all(int(k)==db['records'][name]['seed'] for k,name in entries.items())
                series={a:np.concatenate([result(name,a) for name in entries.values()],axis=1) for a in 'ABC'}
                for label,c in point['cohorts'].items():
                    vectors={}
                    for a,seq in series.items():
                        mask=seq.ravel() if label=='all' else seq[CLIPS.index(int(label))]
                        assert len(mask)==c[a]['n']
                        for i,field in enumerate(['success','position','tilt','drop','hold_fail']):
                            assert ((mask>>i)&1).sum()==c[a][field]
                        vectors[a]=(mask&1).astype(int)
                        assert abs(vectors[a].mean()-c[a]['rate'])<1e-7
                    for name in ('C-B','B-A'):
                        l,r=name.split('-')
                        d=vectors[l]-vectors[r]
                        assert abs(c[name]['diff']-d.mean())<1e-7
                        for k,f in ((1,'better'),(-1,'worse'),(0,'equal')):
                            assert (d==k).sum()==c[name][f]
                    cards+=1
    assert expected_keys==set(db['lookup'])
    for key,items in db['extra'].items():
        if key in ('bg','torsion'):
            tab=pd.read_csv(folder/'background_pairs.csv')
            t=tab[tab.profile.eq(key)&tab.arm.eq('C')].set_index('mass')
            assert [a['x'] for a in items]==sorted(t.index)
            for p in items:
                left,right=[(result(p[k],'C').ravel()&1).astype(int) for k in ('job','other')]
                item=t.loc[p['x']]
                assert db['records'][p['job']]['seed']==db['records'][p['other']]['seed']==item.seed
                assert abs((left-right).mean()-item['diff'])<1e-7
                assert (left>right).sum()==item.better and (right>left).sum()==item.worse
        elif key=='strict':
            t=pd.read_csv(folder/'strict_rates.csv')
            detail=pd.read_csv(folder/'strict_clips.csv')
            t=t[t.arm.isin(list('ABCM'))]
            assert t.same_as_A.all()
            assert [p['x'] for p in items]==sorted(t.mass.unique())
            for p in items:
                for g in 'ABCM':
                    z=result(p['job'],g)&1
                    rec=detail[detail.job.eq(p['job'])&detail.arm.eq(g)].sort_values('clip')
                    assert np.array_equal(rec.success,z.sum(1)) and rec.mass.eq(p['x']).all()
        elif key in ('pulse','sham'):
            support=pd.read_csv(folder/'prefix_outcomes.csv').sort_values(['clip','row'])
            on=pd.read_csv(folder/'onset_rates.csv').query("population=='risk'").set_index('arm')
            assert [p['x'] for p in items]==[20,40,60,100,200,400,600]
            for p in items:
                assert p['eligible']==''.join('1' if e else '0' for e in support.eligible)
                for name,arm in [(p['job'],p['arm']),(p['other'],'S')]:
                    sel=(result(name,arm).ravel()&1)[support.eligible.to_numpy()]
                    assert len(sel)==on.loc[arm,'n'] and sel.sum()==on.loc[arm,'pulse' if key=='pulse' else 'zero']
        else:
            assert key in ('fine','edge')
            r=pd.read_csv(folder/('edge_rates.csv' if key=='edge' else 'fine.csv'))
            assert len(items)==len(r)
            for p in items:
                hit=r.mass.eq(p['x'])
                if key=='edge':hit&=r['repeat'].eq(bool(p.get('rep',False)))
                assert hit.sum()==1
                check=r.loc[hit].iloc[0]
                v=result(p['job'],p['arm']).ravel()&1
                assert len(v)==check.n and v.sum()==check.success
    assert set(represented)==used
    print('HTML roundtrip:',total,'unique episode rows in',len(represented),'job/arm combinations;',
          cards,'plotted point/cohort summaries checked.',flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--tables',type=Path,default=ROOT/'tables')
    p.add_argument('--html',type=Path,default=ROOT/'explorer.html')
    a=p.parse_args()
    validate(a.tables,a.html)

